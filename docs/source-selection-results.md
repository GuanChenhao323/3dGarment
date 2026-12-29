# S256. Four image-selected sources leave most unseen programs outside the candidate set

[Protocol](source-selection.md) · [Image selection](../experiments/structure/predict_source_plans.py) · [Independent scoring](../experiments/structure/grade_source_plans.py) · [Paired differences](../reports/selected_pairs.csv) · [Decision](../reports/selected_plan_gate.csv)

The [source count study](local-parent-support-results.md) allowed a reference to select any four training garments and set continuous amounts. We now require the image to choose them. We leave the Height model and training set fixed. Greedy uses the summed probability of previously uncovered positive typed choices to pick four rows one at a time. Prefix uses the first two. Top ranks four by the original sum, counting duplicates across designs. Shift applies Greedy to another image only for selecting the list. The constrained decoder for each image uses its own scores and only the positive typed decisions offered by its list. It can omit decisions. A training design can supply a mask without supplying all stitches touching that panel. The decoder enforces simultaneous edge coverage.

## Autonomous prediction

Every arm returned all 500 plans. Graph allows panel renaming. Signed retains the cyclic order of stitched edges and their flips. Full also requires one consistent correspondence for operation type, donor side and numerical agreement to 3 mm. Primary amounts use the same refined class medians as Height. [All scores](../reports/selected_scores.csv).

| Set | Source rule | Both counts | Graph | Signed | All types | Directed | Full |
|---|---|---:|---:|---:|---:|---:|---:|
| 500 | Height | 340 | 331 | 323 | 211 | 201 | 119 |
| | Greedy | 338 | 331 | 321 | 210 | 200 | 118 |
| | Prefix | 332 | 326 | 317 | 217 | 206 | 118 |
| | Top | 336 | 330 | 319 | 224 | 213 | 119 |
| | Shift | 13 | 11 | 9 | 4 | 4 | 2 |
| Unfamiliar 111 | Height | 41 | 38 | 32 | 10 | 10 | 5 |
| | Greedy | 37 | 36 | 30 | 10 | 10 | 5 |
| | Prefix | 33 | 32 | 26 | 8 | 8 | 3 |
| | Top | 30 | 27 | 21 | 8 | 8 | 3 |
| New graphs 42 | Height | 8 | 8 | 6 | 0 | 0 | 0 |
| | Greedy | 6 | 6 | 4 | 0 | 0 | 0 |
| | Prefix | 6 | 6 | 5 | 1 | 1 | 0 |
| | Top | 6 | 5 | 3 | 0 | 0 | 0 |

Greedy gained six signed orders over Height and lost eight (−0.4 percentage points, 95% group interval −1.89 to +1.07). On new graphs Greedy gained none and lost two. Its four signed orders fell below the required nine and below Prefix. We stop before coordinate generation.

On Greedy, [copying the first eligible training occurrence](../reports/selected_copies.csv) instead of emitting the median increased complete programs by nine and lost six. The number of correct individual commands on matched named stitches fell from 8,511 to 8,485. Greedy, Prefix and Top reached 121, 121 and 122 full programs with copying. None reached a single full program on new graphs. No solver or 3D quality statement follows from these results.

## Separating selection from assembly

A second pass with reference help checks every original panel name, start vertex, free edge and typed stitch address, as in S255. These [identity checks](../reports/selected_support.csv) are stricter on panel labels than the autonomous signed measure. A model can recover a correct signed order even when the exact target masks are absent. We never subtract these two measurements to assign losses to the decoder.

Of 29 new graph programs supportable from the entire bank with a calibrated scale per varying bundle, only four survived Greedy's selection. Two survived Prefix and none survived Top. Across the full 500, Greedy retained 230 of 459, compared with 164 for Prefix and 145 for Top. The 29 and 459 are ceilings using the real training ranges. The shared scale inside those ranges was never an input to autonomous generation.

## How early do the missing choices appear?

After seeing the four-row results, we [extended the same rankings](../experiments/structure/source_list_depth.py) to 64 rows for the 42 novel images. We reproduced the original list prefixes and all their four-row coverage bits. The [depth table](../reports/source_list_depth.csv) asks how many designs had at least one supporting source for every required decision. Each row is a capacity check under the original names and starts. **We did not decode 64-source plans here.**

| Greedy list size | All masks | Layout | Roles | Adjustable amounts | Copied amounts | Class medians |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 4 | 2 | 2 | 2 | 0 | 0 |
| 4 | 15 | 6 | 4 | 4 | 1 | 1 |
| 8 | 22 | 15 | 8 | 7 | 1 | 1 |
| 16 | 31 | 19 | 11 | 9 | 1 | 1 |
| 32 | 39 | 27 | 19 | 16 | 1 | 1 |
| 64 | 41 | 34 | 28 | 24 | 2 | 2 |

Of the 29 designs with adjustable support in the full training bank, Greedy at four lost 17 to a missing panel mask and eight to missing links or flips after all masks were available. At 64, all 29 had the masks, one lacked the layout and another four lacked a correct type or donor. The remaining 24 were expressible if allowed a reference-selected scale. With independent ranking, the 64-row list reached only nine on this measure, yet it covered four with direct copying versus Greedy's two. Increasing coverage of structural and typed labels does not ensure coverage of observed amounts.

The result motivates testing how often a larger list actually changes the winning layout and whether the correct roles and scales are predictable. It provides no evidence that a model can autonomously recover 24 new programs. This study does not address a new panel vocabulary.

## Reproduction

Use the [Height environment](height-study-replay.md) with S254 and S255 archives present. Run the first-eight checks and replay before full generation. For a sealed study append `--published` to each `--full` command. Keep the case files and origin IDs in the private server directory.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_source_plans.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_source_plans "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features"
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_source_plans "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.predict_source_plans "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features" --full
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_source_plans "$data" "$star" "$paired" "$refs" "$(sha256sum "$star/source_plans/all/done.json"|cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_source_plans "$data" "$star" "$paired" "$refs" "$(sha256sum "$star/source_plans/all/done.json"|cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.grade_source_plans "$data" "$star" "$paired" "$refs" "$(sha256sum "$star/source_plans/all/done.json"|cut -d' ' -f1)" --full
taskset -c 27 "${cpu[@]}" -m experiments.structure.source_list_depth "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features" "$refs" "$(sha256sum "$star/grade_selected_sources/all/done.json"|cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.source_list_depth "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features" "$refs" "$(sha256sum "$star/grade_selected_sources/all/done.json"|cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.source_list_depth "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features" "$refs" "$(sha256sum "$star/grade_selected_sources/all/done.json"|cut -d' ' -f1)" --full
```

Protocol `7c149271`, generation `259b811d`, scoring `9da946d7` with a table filename correction at `3e0f3b91`, depth analysis `339e0f84`. The corrected scoring run reproduced all 500 case contents except the protocol pointer and all five table contents byte for byte. Full receipts start with `9151d5976e9d4424`, `e6c835182bee450d` and `a8c7bfb5a0b311c2`.
