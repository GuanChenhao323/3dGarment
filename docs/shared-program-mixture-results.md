# S293. Whole-program likelihood is insufficient for unfamiliar layouts

[Protocol](shared-program-mixture.md) · [Scores](../reports/mixture_scores.csv) · [Paired changes](../reports/mixture_pairs.csv) · [Decoder choices](../reports/mixture_choices.csv) · [Decision](../reports/mixture_gate.csv)

On the same 500 generated Height layouts, Shared recovers **122 complete programs**, Independent 118 and the original planner 119. Relative to Independent, Shared gains 12 designs and loses eight. The gain is 0.8 percentage points with a 95% paired interval of −0.98 to +2.52 points across 325 groups of reference contours. Relative to the original planner, Shared gains eight and loses five (+0.6 points, −0.40 to +1.70). Neither comparison reaches the predeclared five-design threshold. No new complete program appears on an unfamiliar multigraph in any of the four planners.

| Height reader | All operation types | Also correct donors | Full commands | Minimum full edits |
|---|---:|---:|---:|---:|
| Training lookup | 174 | 163 | 110 | 1,545 |
| Original Height | 211 | 201 | 119 | 1,346 |
| Independent | 223 | 212 | 118 | 1,264 |
| Shared, marginal decoding | 222 | 207 | 121 | 1,272 |
| Shared, joint decoding | 221 | 208 | 122 | 1,305 |
| Whole, reference selection | 264 | 249 | 133 | 1,057 |
| Switch, reference selection | 282 | 262 | 142 | 970 |

All program counts keep 500 in the denominator. Only the 323 signed matches contribute to the edit counts over 7,369 seams. Shared changes the marginal output on 205 designs but gains only two full programs and loses one. It requires 41 more full command edits than Independent despite passing four additional designs. Minimizing individual seam errors and passing entire programs give different rankings.

| Generated plan | Signed matches | Original | Independent | Shared | Shared on 42 novel graphs | Switch on 42 |
|---|---:|---:|---:|---:|---:|---:|
| Height | 323 | 119 | 118 | 122 | 0 | 0 |
| Repeat | 323 | 115 | 115 | 121 | 0 | 0 |
| Address | 314 | 117 | 116 | 121 | 1 | 1 |
| Incident | 325 | 119 | 116 | 124 | 0 | 0 |

On the 111 unfamiliar contours, Shared recovers five full programs on Height, the same as the original planner. A reference selecting the best entire candidate for each design can still recover only five. In the 42 novel graphs, even switching between the proposed commands per seam cannot increase the original full counts. This rules out ranking those proposals alone as a solution on the novel subset. The [next test](mixture-windows.md) uses the full probability distribution to select a numerical command before execution.

## Conditioning and controls

[Model](../experiments/structure/program_mixture.py) · [Training](../experiments/structure/train_program_mixture.py) · [Prediction](../experiments/structure/predict_program_mixture.py) · [Signed grading](../experiments/structure/grade_program_mixture.py)

Each stitch receives embeddings of its panel-pair option, the two selected panel masks and its edge address. The readout also receives a global image feature and one training-height window of the render. A single gate reads the mean structural embedding and the global image feature. With four components, let w(k) be the gate probability and p(i,k) the probability of the command at site i in component k. Independent assigns probability ∏ᵢ ∑ₖ w(k)p(i,k) to an entire program. Shared assigns ∑ₖ w(k)∏ᵢ p(i,k). Thus Independent can make different latent choices across seams, even though the weights are shared. Both models see the same inputs during training and inference. They share the same 1,008,480-parameter architecture, initialization, 18 training orders and optimizer. Their final negative log likelihoods were 11.2284 and 8.6193 per training design during the last epoch. Training likelihood is not the evaluation metric.

Both heads represent 107 concrete commands. The role distribution separates equality, directed ease, directed 1.10 gathers and directed larger gathers. Ease amounts use an evenly spaced grid and larger gathers use training medians within logarithmic bins. The independent test uses the original reference parameters and receiver lengths, without rounding them to these bins. Marginal picks the most probable command at each stitch from Shared. Shared scores that list and the four component modes under the joint mixture. This is a five-list search, not exact optimization over complete programs.

For each criterion use one match preserving cyclic order of sewn edges, partner and flip. Whole allows the reference to choose a different one of the same five lists per design and criterion. Switch allows the reference to choose a command per seam from those lists under a single signed match. Neither is available at inference. These bounds say nothing about the unenumerated mass in the learned distributions.

## Reproduction

Use [the S286 setup](incident-replay.md), the four frozen plan archives and [the signed checks](tuple-replay.md). Code at 194be1c8. Keep a single CPU thread, no GPU and PYTHONHASHSEED=264. Execute the training pair in a new output namespace with the sealed source studies present. Prediction takes no reference input. To check an existing full prediction or grade, append `--published` to the respective full command.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -p no:cacheprovider -q tests/test_program_mixture.py tests/test_program_mixture_grade.py
taskset -c 27 "${cpu[@]}" -m experiments.structure.train_program_mixture "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features" --first
taskset -c 27 "${cpu[@]}" -m experiments.structure.train_program_mixture "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features"
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_program_mixture "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/shared_program_fit/all/done.json" |cut -d" " -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_program_mixture "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/shared_program_fit/all/done.json" |cut -d" " -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_program_mixture "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$(sha256sum "$star/shared_program_fit/all/done.json" |cut -d" " -f1)" --full
sha256sum "$star/shared_program_predictions"/{first,all}/done.json
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_program_mixture "$star" "$paired" "$refs" "$(sha256sum "$star/shared_program_predictions/all/done.json" |cut -d" " -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_program_mixture "$star" "$paired" "$refs" "$(sha256sum "$star/shared_program_predictions/all/done.json" |cut -d" " -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_program_mixture "$star" "$paired" "$refs" "$(sha256sum "$star/shared_program_predictions/all/done.json" |cut -d" " -f1)" --full
sha256sum "$star/shared_program_grade"/{first,all}/done.json
```

| Archive | Pilot SHA-256 | Full SHA-256 |
|---|---|---|
| Fit | `44db265b3cac9e8a6a66618f2ddc733c3c1acbd0ef92599b1be284da219c81d2` | `17eb1ddca70cf155111dcea8c481d198a0eb341fe5a326a6fe44c3e3415e065f` |
| Predictions | `21c505d574dea2fedff4455ba53910fe544cc226e99f18474edeb9ca74d72cb1` | `4d9bb2736c6e6f4a09e7badf19c6b80828f5f27b1500f5af923770ec0bff5821` |
| Signed grades | `12d6d5092bdbf09b6a16e0a4596e6f7cf4698f47872df3c53c7439343859a119` | `ac943c4191d75a67ddd14ca7958cbba57a61f4b9ec5f6000f33bd225635fef47` |
