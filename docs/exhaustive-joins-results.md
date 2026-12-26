# S241. The two replacement rules reach different designs

[Protocol](exhaustive-joins.md) · [Coverage](../reports/exhaustive_hits.csv) · [Decision](../reports/exhaustive_gate.csv) · [Implementation](../experiments/structure/exhaustive_joins.py)

A finite list can miss a target even when its ingredients are present. We removed the 64-edit and 4,096-trial limits from [S239](connected-replacement-results.md). We kept the same 32 training neighbors, the Joint initial prediction and the same legality tests. The question is whether a matching layout exists. Searching with the target known says nothing about whether an image-based model will select it.

## Two independent ways to check a replacement

The [remainder test](retained-remainder-results.md) cuts the target and checks the parts against allowable edits. Here we generate joins from the sources directly. For Serial we can count openings in a proposed stream without compiling every pointer. For Two, every retained panel keeps its degree because each exposed endpoint receives exactly one new mate. The same holds for every transferred panel. We can therefore reject a pair of fragments if the two degree multisets together disagree with the target before enumerating rotations. Self-stitches contribute two. Each potentially successful output goes through the anonymous stream grammar. We stop on an exact match, which also proves a signed hit. We independently reconstruct the winning streams from the edit records. Unmodified hosts remain eligible.

For each of the 111 unfamiliar contours, both signed and exact attainability under Two reproduced S240. The middle columns in the table indicate mutually exclusive outcomes of the two searches. The last column adds both shared and exclusive hits. Each row allows a separate reference choice.

| Population and check | Both | Serial alone | Two alone | Neither | Either |
|---|---:|---:|---:|---:|---:|
| 111 unfamiliar, signed |48|9|9|45|66|
| 111 unfamiliar, exact |19|4|9|79|32|
| 42 novel, signed |8|4|5|25|17|
| 42 novel, exact |6|2|4|30|12|

On novel graphs, Serial led Two by eight to five signed matches in the finite lists. Removing the caps raised Serial to 12 and Two to 13. The early advantage of Serial thus did not survive enumeration. All four exclusive Serial hits passed the necessary retained-host check in S240. We cannot attribute those gains to relaxing the attachment alone. The registered condition of three otherwise blocked hits failed.

Both searches used the same image neighbors. Their union leaves 25 of 42 designs without a signed match even if selection were perfect. The 17 attainable designs bound only these two edit families on this particular bank. They do not bound other generators, several consecutive edits or different training neighbors. Neither graph recovery nor signed matching entails successful coordinates, operation prediction or sewing.

## Replay

Use [the S240 environment and archives](retained-remainder-results.md#replay). The first run stopped on an input-list length mismatch before evaluating a case. Revision `5fdad698` passes only the three source receipts into the search and checks the fourth receipt separately. The complete results are in `exhaustive_joins_checked`. Append `--published` to the module command for a sealed replay.

```bash
taskset -c 27 "${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_exhaustive_joins.py --tb=short
taskset -c 27 "${cpu[@]}" -m experiments.structure.exhaustive_joins "$star" "$data" "$paired" "$refs" "$(sha256sum "$star/retained_remainder/all/done.json"|cut -d' ' -f1)"
python -B -m pytest -q -p no:cacheprovider tests/test_exhaustive_join_reports.py
```

First eight `054e6a71`, full `785609c1`. In the CSV the serial and two columns count exclusive hits.
