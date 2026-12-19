# Tying operation states across generated bundles

[Protocol](tied-bundles.md) · [Shared state decoder](../scripts/tied_bundles.py) · [Blind generation](../scripts/predict_tied_bundles.py) · [Independent checks](../scripts/grade_tied_bundles.py) · [Tests](../tests/test_tied_bundles.py)

**Keep Independent.** The [training links](bundle-alias-results.md) generalized to held program records, but enforcing them on predicted plans raised average complete recovery by only 0.67 designs per 500. The registered threshold was three. The number of correct requests at fixed named addresses fell by 42 across all three repetitions.

## Same drafts of the sewing graph, different programs

The three Typed fits were initialized with seeds 1212, 1214 and 1215. Each predicted its own panel masks and sewing partners. The reader weights are shared. Ordered requests require a single assignment preserving cyclic order and sewing flips, allowing panel renaming and ignoring free-edge subdivisions. The separate named check retains every original address. The numbers below are counts per 500 unless pooled across all three repetitions.

| Reader | Complete ordered | Correct types and directions in order | Named complete | Local 3 mm hits, pooled |
|---|---|---|---|---:|
| Independent | 122 / 117 / 121 | 206 / 198 / 205 | 78 / 75 / 74 | 24,968 |
| Mask | 122 / 117 / 121 | 206 / 198 / 205 | 78 / 75 / 74 | 24,968 |
| State | 122 / 117 / 121 | 208 / 201 / 210 | 78 / 75 / 74 | 24,949 |
| Amount | 123 / 117 / 122 | 206 / 198 / 205 | 78 / 75 / 74 | 24,924 |
| Tied | 123 / 117 / 122 | 208 / 201 / 210 | 78 / 75 / 74 | 24,926 |
| Shift | 116 / 110 / 116 | 182 / 174 / 183 | 71 / 67 / 68 | 24,277 |
| Uniform | 119 / 113 / 119 | 179 / 170 / 177 | 75 / 71 / 72 | 24,670 |

[Scores](../reports/tiebundle_scores.csv) · [Paired intervals and changes](../reports/tiebundle_effects.csv) · [Group counts](../reports/tiebundle_links.csv). The primary difference was +0.13 percentage points, with a paired image interval of [0.00, +0.40] and a signed-contour interval of [0.00, +0.43]. Both new passes also passed with Amount alone. On the 111 unfamiliar contours the number of full programs was unchanged in every arm and initialization. The 42 novel graphs are a subset. These are repeated development checks.

## What did tying change?

Among the Typed plans, 285 / 283 / 284 designs contained eligible groups. Of 2,633 groups across repetitions, 144 initially had an incompatible combination of labels and 889 had a legal state but disagreeing scalar values. The shared decoder changed 195 bundle labels and 1,798 amounts with the same label (threshold 1e-6). For the states selected, 1,401 shared scalar slots could replace 3,239 separately stored slots. This count excludes group and state identifiers. It does not measure a file-size reduction.

At fixed named addresses, total direction hits increased by 62, yet 3 mm hits decreased. The gain/loss entries for local hits sum positive and negative **per-design net changes**. They do not count individual flipped seams. We [test which original hits the shared representation can preserve](tie-capacity.md) separately before attributing this loss to the imposed ties.

Use the [prior study variables](typed-links-results.md#replay), fixed interval predictors and discovered links. Run `twice scripts/predict_tied_bundles.py "${d[@]}" "$star"`, then `twice scripts/grade_tied_bundles.py "$star" "$paired" "$refs"`. The single full replay flags are `--replay` and `--published` respectively. Full receipts begin f9939355 and 81796000.
