# S444. Seven of twelve missed drawings satisfy the reference under a different map

[Protocol](paired8-signed-residual.md) · [Counts](../reports/paired8_signed_residual.csv) · [Decision](../reports/paired8_signed_decision.csv)

We took the actual solved curves from [S443](paired8-exclusive-results.md). A candidate map may rename panels and shift the start on each oriented sewing cycle. It must preserve stitch partners, flips, the next sewn edge within each panel and isolated panels. It may ignore the number of intervening unsewn edges. For each connected component, choosing one starting pair determines its entire mapping. We propagate those choices, then match components one to one. A row passes only if every stitch passes under one consistent assignment.

The length test compares the projected seam curves with the target requirement using the actual projected receiver. The command test compares the predicted operation, donor and value with the original reference instruction at its target receiver. Passing both requires a common map. An assignment that satisfies the two tests on separate maps does not qualify. We checked all 141 complete Geometry transfers and all 126 complete Program transfers, including every verified and Joint case.

## Where the ordinary map was incomplete

| Drawing and policy | Signed but incomplete | Can keep panel map | Lengths | Commands | Both | Both keeping panels |
|---|---:|---:|---:|---:|---:|---:|
| Geometry + Procedure | 48 | 14 | 14 | 12 | 12 | 4 |
| Geometry + Equal | 48 | 14 | 17 | 7 | 7 | 0 |
| Program + Emitted | 56 | 16 | 15 | 19 | 14 | 8 |
| Program + Procedure | 56 | 16 | 15 | 14 | 12 | 6 |
| Program + Equal | 56 | 16 | 15 | 8 | 6 | 0 |

The 48 and 56 are counts of drawings from different generators. Some correspond to the same image. Even the favorable search found no length pass for 34 of the 48 Geometry + Procedure drawings and 41 of the 56 Program + Emitted drawings. The latter group includes both structurally compatible Program drawings on the 111 unfamiliar contours. Thus alternative assignment alone cannot remove most of this deficit.

## When the other generator verified

Twelve of the 30 discordant images had a signed but incomplete match on the losing drawing, six in each arm. Two Geometry + Procedure drawings and five Program + Emitted drawings satisfied both the projected lengths and the instructions on a common map. All seven met their own commands and had no cutting failure. One Geometry and all five Program cases could keep the panel map. The six Program cases all admitted a common command map, but only five admitted compatible lengths. On those same six drawings, Procedure passed both checks on three and Equal on none, although Equal met the lengths on five. This is another reason to audit what the model requested.

The seven successes refer to a favorable choice of correspondence with target access. They do not add to the 76 official verifications in either arm. This screen also omits full checker requirements and stability under rematching. We [test changes to the assignment of unsewn edges](paired8-free-edge-competition.md) without selecting a map by its residual.

## Reproduction

Use the [S443 archives](paired8-exclusive-results.md#reproduction) and the unchanged validation references. Use the [four-step pilot and replay function](draft-role-graph-results.md#reproduction).

```bash
run_stage experiments.structure.paired8_signed_residual "$ROOT" "$VALIDATION" "$ADDRESS" "$REFS"
python -B -m pytest -q -p no:cacheprovider tests/test_paired8_signed_residual.py tests/test_paired8_signed_tables.py
```

Protocol ee9832a2. The first pilot attempted to read the cutting flag from a reduced table. Revision 53970a77 obtains it from the original per-drawing grade. Full receipt `4887d8aaa2de303b32569b1cc134b53200b18faca00b7a5a7255d5f05ed88c43`.
