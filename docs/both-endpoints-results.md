# S356. Conditioning on both endpoints lost fourteen graph matches

[Protocol](both-endpoints.md) · [Scores](../reports/both_scores.csv) · [Paired changes](../reports/both_pairs.csv) · [Decision](../reports/both_gate.csv) · [Roster exchange](crossed-panel-sets.md)

A pair with a missing endpoint cannot carry a seam. We tested whether treating such a case as a negative training example harms recovery of unfamiliar connections. From 2,020,000 training bundle slots we retained 181,942 positive examples and 55,936 disconnections between present panels. We removed 1,782,122 forced absences. The model kept all 301,662 stitches. Both and Untreated share parameters and image features. Only Both removes the cost of an empty connection when at least one endpoint is absent.

| Image reader | Designs | Panel count | External adjacency | Panel multigraph | Signed sewing order | Complete program |
|---|---:|---:|---:|---:|---:|---:|
| Joint |500|419|369|347|336|117|
| Untreated |500|6|5|5|5|1|
| Both |500|415|359|333|320|116|
| Joint on unfamiliar graphs |42|24|13|8|7|0|
| Both on unfamiliar graphs |42|24|11|4|3|0|
| Joint on new external graphs |14|6|3|3|2|0|
| Both on new external graphs |14|5|1|0|0|0|

Every arm returned a valid plan on every image. Untreated charges the empty class even on unavailable pairs where training supplied no loss. It demonstrates the effect of a mismatched decoder. It provides no evidence that the conditional estimator beats Joint.

With the correction, Both gained 19 graphs and lost 33 against Joint. The difference was −2.8 percentage points with a 95% contour-cluster interval of [−5.74, 0.00]. Signed order gained 19 and lost 35, a difference of −3.2 points [−6.26, −0.39]. For complete programs the gain was six and the loss seven, or −0.2 points [−1.66, 1.17]. These are exploratory contrasts on a repeatedly used development split. On 42 unfamiliar graphs the change in graph hits was one gain and five losses. Both recovered seven graphs on the 116 cases missed by all five previous readers, none in the 30 unfamiliar cases among them. No coordinate experiment follows.

The numerical diagnostic uses an independent reference to test feasibility within the training range. Both could reach 214 complete programs by changing amounts alone and 298 by changing roles and amounts. Joint could reach 208 and 310. Under Both, none of the three signed matches on unfamiliar graphs could pass by changing amounts alone. With alternative role options, two could pass. These counts describe commands before drawing coordinates.

## Reproduction

Use the archived inputs and environment of [S352](linked-layouts-results.md). Run from the research checkout with the scripts directory on PYTHONPATH, single-thread CPU and an experiment root outside the repository. Reuse the frozen Joint and S353 receipts. The included tests enumerate all legal solutions to small problems with a loop, an optional panel, a disconnection and a cross-panel seam, and check the gradient mask.

```bash
run() { local module="$1"; shift; python -B -m "experiments.structure.$module" "$@"; }
receipt() { sha256sum "$star/$1/all/done.json" | cut -d" " -f1; }
stages() { run "$@"; run "$@" --published; run "$@" --full; }
images=("$ft" "$data" "$serial" "$plain")
views=("$star" "$v/features" "$v/../features")
train=("${images[@]}" "$paired" "${views[@]}")
run train_both "${train[@]}" --first
run train_both "${train[@]}"
readers=("${images[@]}" "${views[@]}" "$(receipt both_fit)")
stages predict_both "${readers[@]}"
sealed=("${readers[@]}" "$(receipt both_plans)")
run verify_both "${sealed[@]}"
stages grade_both "$star" "$paired" "$refs" "$data" "$(receipt both_plans)"
run grade_both "$star" "$paired" "$refs" "$data" "$(receipt both_plans)" --full --published
```

Training receipts start 211fbddf and 46150bab, generation 32a91eeb and 4b06ca3c, evaluation 2913b089 and 365328dd. The fast verifier checks decoded covers, operations and competing costs across the three proposals per design. It cannot exclude a better unobserved plan. Full prediction replay uses `predict_both` with `--full --published`.
