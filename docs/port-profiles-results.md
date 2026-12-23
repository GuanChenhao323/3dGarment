# Extra local options do not guarantee the right garment

[Protocol](port-profiles.md) · [Coverage](../reports/port_profiles.csv) · [Paired changes](../reports/port_profiles_pairs.csv) · [Decision](../reports/port_profiles_gate.csv)

The first prediction remained fixed. For candidates two to four we added a unit reward for each occupied slot exhibiting a previously unused connection pattern. Named retains the neighbors' names. Profile uses self stitches and the sorted numbers of stitches to different neighbors. Both are changes to the generator. Each row below uses only its own four candidates.

| Generator | Search | Correct graph in list / 42 | Recombination / 42 | Local upper bound / 42 | Correct graph in list / 500 | Recombination / 500 | Exact contour in list / 500 |
|---|---|---:|---:|---:|---:|---:|---:|
| Plain | Original | 6 | 7 | 7 | 368 | 378 | 211 |
| Plain | Named | 4 | 14 | 16 | 366 | 423 | 215 |
| Plain | Profile | 4 | 13 | 17 | 361 | 411 | 215 |
| Typed | Original | 6 | 8 | 8 | 365 | 376 | 210 |
| Typed | Named | 3 | 9 | 17 | 357 | 399 | 208 |
| Typed | Profile | 3 | 6 | 18 | 353 | 383 | 209 |

All lists reached four proposals. One Typed search under each diversity objective reached the node limit, both outside the unfamiliar graphs. All designs remain in the denominator. Search visited 108,177 nodes for Profile versus 130,748 for Named under Plain, and 300,401 versus 433,229 under Typed. The original single search used 48,902 and 127,258 respectively.

On the 42 unfamiliar graphs Profile supplied local multiplicities for ten more designs in each arm. Yet it gained no direct hits and lost two under Plain and three under Typed. On all 500, graph availability gained 17 and lost 24 under Plain, gained 17 and lost 29 under Typed. Profile fails both advancement checks. On the overlapping 111 unfamiliar contours it contained seven correct contours under Plain and four under Typed, down from eight and ten.

The promising distinction is between assembling panels and generating whole alternatives. Plain Named permitted a correct recombination on 14 of 42, seven gains and zero losses versus the original recombination. This used target-assisted evaluation. No automatic choice has demonstrated those 14 recoveries. The first predictions still cover only four graphs under Plain and three under Typed on these 42. Further work should examine why Typed has a much larger gap between local support and compatible assemblies.

## Reproduction

Use the [server setup](port-panel-results.md#replay). For fresh results run the first command with `--first` and then with no flag. After sealing all predictions, repeat that sequence for the second command. The following commands replay both stages. The final command verifies the S67 through S71 receipts and re-aggregates the published tables from private case files without fitting a model.

```bash
"${cpu[@]}" "$s/port_profiles.py" "$ft" "$star" "$paired" "$v/features" "$v/../features" --published
"${cpu[@]}" "$s/grade_port_profiles.py" "$ft" "$star" "$paired" "$refs" --published
"${cpu[@]}" "$s/check_port_studies.py" "$ft" "$star" "$paired" "$refs"
```
