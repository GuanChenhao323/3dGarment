# S259. Local evidence helps sleeve decisions more than cuff decisions

[Protocol](branch-role-evidence.md) · [Score replay](../experiments/structure/branch_role_evidence.py) · [Segment results](../reports/branch_role_effects.csv) · [Whole designs](../reports/branch_role_totals.csv) · [Decision](../reports/branch_role_gate.csv)

We fixed the original image-selected 64 training sources and supplied the reference layout from [S257](wide-source-results.md). Height adds a global score and a score from one of four height windows. For one or both terms we used the image 250 ranks away. Shifting this way twice restores the original index. We recovered all 500 original logit arrays exactly and replayed the operation labels at every tested address. The 28 primary layouts admit all required roles. The experiment measures sensitivity of the remaining decision to each branch. The correct image still informed the list in every condition.

| Image branch replaced | Sleeve or BodiceHalf / 460 | Cuff classes / 150 | Both / 610 | All types / 1,445 | Types and donors / 1,445 | Whole directed / 28 |
|---|---:|---:|---:|---:|---:|---:|
| Neither | 419 | 127 | 546 | 1,311 | 1,301 | 3 |
| Local | 398 | 129 | 527 | 1,262 | 1,250 | 3 |
| Global | 402 | 128 | 530 | 1,277 | 1,261 | 6 |
| Both | 369 | 130 | 499 | 1,211 | 1,191 | 1 |

The correct local branch gained 39 sleeve and cuff types and lost 20 against local replacement. It helped nine designs, hurt five, and tied on fourteen. The net 19 exceeded the registered threshold of ten with unchanged complete type count. Sleeve and BodiceHalf alone contributed a net 21. Cuffs lost two. On component joins the correct local branch gained 51 and lost 19.

The replacement controls can create incompatible visual features. With the global image shifted, the count of complete directed programs rose from three to six while 40 fewer individual directions were correct. The whole-design counts were also 3, 3, 6 and 1 on the 34 supported layouts and on the nested 24 with adjustable support. These are overlapping sensitivity checks. The result is insufficient to recommend replacing global information or to claim that more local supervision improves generation.

## Research decision

The prespecified condition for testing localized supervision passed. Compare the same generated structures with and without explicit learning of the directed role given that a connection exists. At present the refinement logit must account for presence, layout and command. For the new comparison keep the training rows, visual inputs, parameter count and schedule matched. Keep any emitter metadata on the scoring side. Evaluate full plans on all 500 images independently of the forced-layout result. Retain a count of correctly directed requests alongside complete designs, since they moved in opposite directions under global replacement.

## Reproduction

Use both the [source-list](wide-source-results.md#reproduction) and [call](call-type-results.md#reproduction) receipts. The pilot also runs four eligible designs. For a sealed full replay use `--full --published` on the last line.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.branch_role_evidence "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features" "$refs"
taskset -c 27 "${cpu[@]}" -m experiments.structure.branch_role_evidence "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features" "$refs" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.branch_role_evidence "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features" "$refs" --full
```

Protocol `6ee4de43`, implementation `f3719d1b`. The receipts start with `c94c3985650d682b` and `462ff07657c78e7a`.
