# S265. Common response signs can conceal distinct absolute gather amounts

[Protocol](gather-sharing.md) · [Scoring](../experiments/structure/gather_sharing.py) · [Intervals](../experiments/structure/shared_gather_intervals.py) · [Groups](../reports/gather_sharing_groups.csv) · [Changes](../reports/gather_sharing_counts.csv)

We evaluated the 177 failing requests selected for [S264](gather-response-results.md). Group membership used the signs of changes with respect to the tested design parameters. The 43 groups included 36 spanning multiple panel pairs and 18 crossing sewing calls. All 177 requests had at least one consistent signed response.

| Assignment of a continuous ratio | Variables across 26 | Compatible designs / 26 | Variables across 20 multi-pair cases | Compatible designs / 20 |
|---|---:|---:|---:|---:|
| Entire design | 26 | 13 | 20 | 8 |
| Response signs | 43 | 16 | 37 | 11 |
| Native call | 61 | 16 | 55 | 11 |
| Predicted pair | 130 | 26 | 122 | 20 |
| Unrestricted interval stabbing with reference | 49 | 26 | 42 | 20 |

The last row gives the sum of exact minimum counts for these receiver intervals, permitting a different partition per design. No single interval was empty. The size-preserving shuffle passed 2,703 of 5,200 draws overall and 1,703 of 4,000 in the multi-pair subset. These are random partitions of repeated cases. They are not independent observations.

The same 16 designs with compatible baseline response groups could use one multiplicative change per group at every tested step. The largest receiver in each group supplied that change. Freshly choosing an amount for each edited state admitted the same 16 designs across 1,142 edited states in total. Of 22 designs where one control reached multiple bundles, twelve passed the shared change test.

Of the 20 multi-pair designs, 11 passed the [joint criterion](../reports/gather_sharing_gate.csv). This clears the predeclared half threshold by one case. All nine losses already occurred at baseline. An additional inspection of the incompatible groups in those nine designs found eight MetaGarment joins with two distinct target ratios and one SkirtLevels group with three. The remaining incompatible design outside the subset also involved a MetaGarment join. See the private inspection below. Response and native-call groupings passed exactly the same designs.

The shared changes use privileged program responses. They apply to selected failures, with no protection yet for previously correct requests. For prediction we need a partition obtainable from the generated graph and a test covering every gather, including the ones already correct.

## Reproduction

Use the [S264 environment](gather-response-results.md#reproduction). No further native perturbations are needed. For a published full run add `--published` to the full command.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.gather_sharing "$star" "$paired" "$refs" "$(sha256sum "$star/native_gather_response/all/done.json" | cut -d' ' -f1)"
taskset -c 27 "${cpu[@]}" -m experiments.structure.gather_sharing "$star" "$paired" "$refs" "$(sha256sum "$star/native_gather_response/all/done.json" | cut -d' ' -f1)" --published
taskset -c 27 "${cpu[@]}" -m experiments.structure.gather_sharing "$star" "$paired" "$refs" "$(sha256sum "$star/native_gather_response/all/done.json" | cut -d' ' -f1)" --full
sha256sum "$star/gather_sharing"/{first,all}/done.json
```

Protocol `a460f8ff`, implementation `decd5c01`. First and full receipts begin with `e320664fd3fdecc8` and `52ae19afd62fd6bd`. The following optional inspection returns only counts. Keys for the joint table are multi-pair membership, response success, call success and single-value success. For incompatible groups the keys are multi-pair membership, constructor classes, number of calls, presence of a parameter path, distinct ratios and any failed edit.

```bash
taskset -c 27 "${cpu[@]}" - "$star" <<'PY'
import sys,json,collections,pathlib
root=pathlib.Path(sys.argv[1])
s=collections.Counter()
j=collections.Counter()
d=collections.Counter()
for path in sorted((root/"gather_sharing").glob("case_*.json")):
 row=json.loads(path.read_bytes())
 if not row["tested"]:continue
 r=json.loads((root/"native_gather_response"/path.name).read_bytes())
 z=row["metrics"]
 large=z["bundle"]["groups"]>=3
 j[large,z["response"]["pass"],z["call"]["pass"],z["single"]["pass"]]+=1
 for g in row["groups"]:
  ids=g["ids"]
  a=[r["seams"][k] for k in ids]
  if not g["baseline"]:
   s[large,tuple(sorted(set(x["family"] for x in a))),len(set(x["call"] for x in a)),bool(any(x["params"] for x in a)),len(set(x["ratio"] for x in a)),bool(g["bad_edits"])]+=1
   moving=[key for key,v in r["edits"].items() if v["status"]=="ok" and all(abs(v["columns"][0][k])>3 for k in ids)]
   d[tuple(moving)]+=1
print(j,s,d,sep="\n")
PY
```
