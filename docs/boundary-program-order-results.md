# S316. Which new structures carry the intended commands?

[Protocol](boundary-program-order.md) · [Scores](../reports/boundary_order.csv) · [Changes from Height](../reports/boundary_transitions.csv)

Use one correspondence for all stitches on a design. Allow cyclic shifts and panel renaming. Each test requires the previous conditions and also the next one. The signed test keeps cyclic sewing order and flips and ignores free-edge runs. The exact test also retains the free edges. Full requires the correct operation on every seam, including donor side when applicable and the existing 3 mm numerical test. These are tests of instructions on discrete structures, independent of generated coordinates.

| Planner | Signed | Also type | Also donor | Also value | Modal full | Exact | Exact and full |
|---|---:|---:|---:|---:|---:|---:|---:|
| Height |323|211|201|119|110|195|78|
| Slot |330|227|214|119|111|203|78|
| Marginal |325|217|203|112|108|207|77|
| Joint |336|222|209|117|112|211|79|
| Rank |273|183|172|101|93|146|66|
| Split |305|211|200|119|109|158|74|

Each count uses all 500 images. The modal reader substitutes the most frequent training operation alternative for the source option on the very same structure. The predicted reader yielded six full gains and one loss over the modal reader on Joint under signed matching. Modal and predicted instruction results are separate from the original named-address grades.

## A paired accounting of the 27 new signed matches

Compared with Height, Joint recovered 27 new signed orders. Eighteen failed at type, two more at donor side, six at the numerical test and one passed. All 14 lost signed orders had already failed a command requirement under Height. On the 309 where both signed orders passed, Joint gained three full programs and lost six. Thus the net change in signed program successes was 1 + 3 − 6 = −2. Among the 30 new exact matches, four passed all commands. Two of 14 lost exact matches had passed, with another two gains and three losses on common exact matches. The net change was +1.

None of the six planners recovered a complete signed program on the 42 unfamiliar graphs. Joint recovered seven signed orders, but none admitted all predicted command types. Two admitted the modal types and donor directions. The comparison calls for testing whether type and donor supervision can remain attached to the right pair as boundary structure changes. It supplies no evidence of accurate coordinates or a successful garment simulation.

## Reproduction

After [S314](boundary-energy-results.md#reproduction) and [S315](ordinal-cover-results.md#reproduction), run the first eight and check the same archive before extending to 500. For an existing full archive only the last verification is needed.

```bash
cmd=(experiments.structure.boundary_program_order "$star" "$paired" "$refs" "$(sha256sum "$star/ordinal_grade/all/done.json" |cut -d' ' -f1)")
"${cpu[@]}" -m "${cmd[@]}"
"${cpu[@]}" -m "${cmd[@]}" --published
"${cpu[@]}" -m "${cmd[@]}" --full
"${cpu[@]}" -m "${cmd[@]}" --full --published
"${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_boundary_program_order*.py tests/test_ordered_instructions.py
```

Code 504d5211. Pilot `e7dc1bbb229f`, full `1a348590fb86f0d3e191f7cc84ea9c7117eceac9b101b52fba10f832d4e7c111`.
