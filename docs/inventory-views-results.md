# S341. The image cohorts contain both front and back views

[Audit design](inventory-views.md) · [Manifest counts](../reports/inventory_view_sources.csv) · [Results by view](../reports/inventory_view_scores.csv)

The frozen training roster has 5,024 front and 4,976 back files. Development has 251 front and 249 back files. Geometry and Program have the same single file per paired input. No render base path occurs with both suffixes in either roster. The 79 training and four development feature blocks have matching archived render hashes across the three feature sources. The original shared images were unavailable during this check. We verified roster hashes, view suffixes and archived extraction records. We could not inspect the pixels again.

This corrects the earlier description of the paired input as a front render. In particular the historical [S244 protocol](height-supervision.md) uses that wording. The original protocol and scores stay fixed. The separate 112-image external study used front views.

| Single input | Designs | Joint graph | S340 Program graph | Gained | Lost | S339 count exclusions among prior misses |
|---|---:|---:|---:|---:|---:|---:|
| Front | 251 | 173 | 171 | 13 | 15 | 51 of 57 |
| Back | 249 | 174 | 165 | 6 | 15 | 52 of 59 |

The aggregate −11 graphs for S340 Program includes a net −2 on front views and −9 on back views. The count obstruction is common in both groups. The groups contain different cases. Neither contrast estimates what happens when a second view is added to one input. The [PatternGSL project](https://lagrangeli.github.io/PatternGSL/) describes an auxiliary synthesized back view. Such synthesis would require its own control. It would not yield an independently observed view.

## Reproduction

Use only S340 and S339 private receipts and the paired development metadata. No additional rendering or dataset traversal. Script revision c1096525, receipt 6e95d2cb.

```bash
python -m experiments.structure.inventory_views "$star" "$paired" "$ft" "$v/features" "$v/../features"
python -m experiments.structure.inventory_views "$star" "$paired" "$ft" "$v/features" "$v/../features" --published
python -m experiments.structure.inventory_views "$star" "$paired" "$ft" "$v/features" "$v/../features" --full
python -m experiments.structure.inventory_views "$star" "$paired" "$ft" "$v/features" "$v/../features" --full --published
```
