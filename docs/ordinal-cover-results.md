# S315. Moving the stitch addresses loses sewing order

[Protocol](ordinal-cover.md) · [Counts](../reports/ordinal_scores.csv) · [Paired changes](../reports/ordinal_pairs.csv) · [Affected plans](../reports/ordinal_changes.csv) · [Gate](../reports/ordinal_gate.csv)

We kept Height's frozen image scores. Each panel offers an ordered list of sewn edges and a separate set of free edges. With ordinal cover, a link may ask for the third sewn edge regardless of how many free edges precede it. Entire bundles move together. Training supplied 181,942 nonempty bundle occurrences. Of the 3,050 original options including masks and empty choices, 725 admitted more than one joint rank tuple. Expansion gave 4,409 choices. Every training tuple expanded to the original addresses.

| Image decoder | Graph /500 | Signed /500 | Exact /500 | Named /500 | Signed /111 | Graph /42 | Signed /42 | Exact /42 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Absolute |331|323|195|77|32|8|6|4|
| Rank |324|273|146|65|18|7|3|1|
| Split |325|305|158|74|27|8|4|2|

On the primary 42 inputs Rank gained zero signed orders and lost three against Absolute, a change of −7.14 percentage points (paired 95% contour-cluster interval −16.67 to 0). Split gained zero and lost two. Across 500 inputs Rank gained zero and lost 50 (−10.00 points, −13.67 to −6.92). Adding the log conditional frequency of each variant recovered part of the deficit. Split gained one and lost 19 against Absolute (−3.60 points, −5.53 to −1.94). Both returned a plan for every image.

## Where the outputs changed

Rank moved one or more source operands in 291 designs, changed the set of panels in 13, changed edge counts on panels present in both outputs in 113 and changed panel-pair stitch multiplicities in 36. These sets overlap. For Split the counts were 277, 17, 114 and 46. The final addresses of at least one whole bundle fell outside the original training options for its panel pair in 170 Rank designs and 134 Split designs. This includes changes to the combination of positions even when the individual positions were seen. Only one design in each subset had an exact discrete contour and neither subset contained a full named success.

Both methods missed the drawing gate. Split produced a previously missing correct stitch count on one of the 14 capacity failures, with the wrong number of panels. The [score replay](ordinal-preference.md) checks whether new arrangements won by a strict preference.

## Reproduction

Use the [S314 environment](boundary-energy-results.md#reproduction), S243 training archives and the original 500-image development references. Absolute is called height in the tables. Run prediction before grading. Use the first three calls per stage to generate fresh results. Use the last call per stage to replay a completed archive and check the published tables.

```bash
predict=(experiments.structure.predict_ordinal_cover "$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$v/../features")
for stage in predict grade; do
  if [[ $stage == predict ]]; then
    cmd=("${predict[@]}")
  else
    cmd=(experiments.structure.grade_ordinal_cover "$star" "$paired" "$refs" "$(sha256sum "$star/ordinal_plans/all/done.json" |cut -d' ' -f1)")
  fi
  "${cpu[@]}" -m "${cmd[@]}"
  "${cpu[@]}" -m "${cmd[@]}" --published
  "${cpu[@]}" -m "${cmd[@]}" --full
  "${cpu[@]}" -m "${cmd[@]}" --full --published
done
"${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_ordinal_cover*.py
```

Code 199bb6fc and b06d53ee. Pilot receipts `c32860e4bb07` and `f58285a45a8f`. Full receipts `920baca259dd` and `75c9901dee46`.
