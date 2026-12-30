# S339. Counts alone exclude 103 of 116 absent graphs

[Protocol](anonymous-score-gaps.md) · [Costs and first exclusions](../reports/anonymous_gaps.csv) · [Assignment code](../experiments/structure/anonymous_cost.py)

The same 116 images missed by all five leaders were also missed by every S338 arm. We asked how much utility Count would have to give up to reach a correct graph, with free panel renaming. Correctness here concerns the multigraph, including loops and isolated panels. No information about target names, numeric commands or drawing quality is rewarded in the objective.

| Population | Count multisets | Shared panel identities and partners | Full port cover and limits | Median utility gap |
|---|---:|---:|---:|---:|
| Prior misses, 116 | 103 | 9 | 4 | 5.748 |
| Unfamiliar contours, 59 | 52 | 5 | 2 | 6.682 |
| Unfamiliar graphs, 30 | 25 | 3 | 2 | 5.943 |

The columns identify the **first** restriction that forces a cost more than 0.00001 above the selected drawing plan. The three populations overlap. H allows arbitrary slot assignments of the two target count multisets. G links those decisions into the correct anonymous graph. F also requires a compilable cover. We found and verified an optimal full witness in every case. No ties, rejections or unknown cases remained. The aggregate CSV gives gaps in millionths of utility.

Since the utility for a single slot ranges from zero to one, the median gap of 5.748 represents several slots' worth of accumulated preference. It is not a count of required edits. Only four gaps fell below one. Even reconciling all exact addresses would leave the count preference obstacle on 103 images. This finding is conditional on the tested utility and five predictors. It motivates testing aggregate count supervision on the image model, with an explicit operation-based comparison.

## Reproduction

Use the frozen [S338](full-menu-recovery-results.md#reproduction) outputs and S336 feature paths. Verify eight missing designs separately from the standard eight-image replay. Full receipt fc424e72 at revision 8a8a36b8. Full solutions and reference-dependent witnesses stay private.

```bash
python -m pytest -p no:cacheprovider -q --tb=short tests/test_anonymous_cost.py
python -m experiments.structure.anonymous_gaps "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$paired" "$refs" "$(sha256sum "$star/full_menu_grade/all/done.json"|cut -d' ' -f1)" --probe
python -m experiments.structure.anonymous_gaps "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$paired" "$refs" "$(sha256sum "$star/full_menu_grade/all/done.json"|cut -d' ' -f1)"
python -m experiments.structure.anonymous_gaps "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$paired" "$refs" "$(sha256sum "$star/full_menu_grade/all/done.json"|cut -d' ' -f1)" --published
python -m experiments.structure.anonymous_gaps "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$paired" "$refs" "$(sha256sum "$star/full_menu_grade/all/done.json"|cut -d' ' -f1)" --full
python -m experiments.structure.anonymous_gaps "$ft" "$data" "$serial" "$plain" "$star" "$v/features" "$v/../features" "$paired" "$refs" "$(sha256sum "$star/full_menu_grade/all/done.json"|cut -d' ' -f1)" --full --published
```
