# Paired images rarely isolate an entire change of sewing structure

[Protocol](matched-switches.md) · [Script](../scripts/audit_matched_switches.py) · [Counts](../reports/contrastedit_counts.csv) · [Decision](../reports/contrastedit_gate.csv)

A single training garment can often supply a needed replacement. Can two real training garments show the visual difference it makes? We required identical structure outside the changed groups. For example, if the change adds a sleeve and reconnects its cuff, a pair in which the skirt also changes structure is inadmissible. Other properties such as length and color can still change. We averaged each side within each shared structural context, then weighted contexts equally.

The evaluator supplied both endpoints of every [recorded change](option-source-results.md) and the groups it must modify. We removed contexts identical to the rest of the proposed or target structure. This tests the transfer of visual evidence for a known change. Even a perfect preference would leave open how to find the right change from the input image alone.

## What the 10,000 training designs contain

These are the 57 components containing at least one unavailable choice across 32 missed orders on 42 new panel graphs. Fine records the full masks and link bundles. Graph keeps panel presence and pair multiplicity.

| Resolution | Same on both sides | At least one side absent | Both exist but never in the same remaining context | All shared contexts excluded | Transferable |
|---|---:|---:|---:|---:|---:|
| Fine | 0 | 25 | 13 | 0 | 19 |
| Graph | 11 | 5 | 7 | 0 | 34 |

The previous test found 34 replacements with at least one training occurrence at fine resolution. Here 23 of the 57 have no replacement, two more lack the original side despite having a replacement, and another 13 have no shared context. Only six of the 32 designs have pairs for **all** their required changes. In four designs none of those changes affect named panel presence or multiplicity. These designs are excluded from positive graph-only votes. Some changes to order and individual addresses are invisible to this simpler graph.

## Visual preference

For each change a strict vote means the query feature is closer to the after centroid. A design needs every relevant vote and at least one contrast. Graph only ignores changes with identical endpoints at graph resolution. Rotated changes the query image. Unmatched uses all examples on each side after excluding query contexts, evaluated on the very same supported changes.

| Missing orders | Resolution | Supported designs | All votes for change | Rotated | Unmatched | Held-out parts | Balanced accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| 136 of 500 | Fine | 41 | 14 | 18 | 15 | 65 | 58.91% |
| | Graph only | 72 | 29 | 26 | 31 | 102 | 60.81% |
| 69 of 111 unseen contours | Fine | 17 | 5 | 8 | 4 | 30 | 60.19% |
| | Graph only | 35 | 16 | 16 | 17 | 53 | 62.93% |
| 32 of 42 new graphs | Fine | 6 | 1 | 0 | 0 | 16 | 57.03% |
| | Graph only | 18 | 8 | 5 | 9 | 29 | 64.43% |

Held-out accuracy gives each part equal weight. Within that part each shared context in turn supplies two held-out mean features. The remaining matched contexts define both centroids. The two sides receive equal weight and ties get half credit. This controls for always preferring one endpoint. These are training-context comparisons on edits selected from development failures. Repeated changes and reused training designs preclude treating the observations as independent.

Neither comparison crossed the gate for a new blind classifier. Even at graph resolution the matched count of eight falls short of nine unmatched, and 64.43% is below the registered 65% threshold. This evidence applies to these centroids and this fixed choice of changes. It cannot show that information about construction is absent from the image.

## Replay

Use the paths and single-thread environment of the [four-proposal experiment](length-before-links-results.md). Keep [the original source witnesses](option-source-results.md) on the server. The first command below runs the tests. The next runs the pilot and complete study, requiring exact pilot agreement. The final command recomputes matches and compares their identities, scores and reports.

```bash
${cpu[@]} -m pytest -q -p no:cacheprovider tests/test_matched_switches.py
${cpu[@]} scripts/audit_matched_switches.py "${d[@]}" "$star" "$paired"
${cpu[@]} scripts/audit_matched_switches.py "${d[@]}" "$star" "$paired" --published
```
